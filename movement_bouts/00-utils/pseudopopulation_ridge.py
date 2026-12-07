"""Repeated held-out ridge decoding on fixed neural pseudopopulations.

No PCA or bout matching happens here. Split identities and shuffled training
targets are shared across activity modes and time bins. Scaling and alpha
selection are fitted inside the training set, including each inner CV fold.
"""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neural_extraction import window_bin_offsets
from pseudopopulation_matching import CONDITIONS, ROW_NAMES, sha256_file


def _validate_inputs(prepared, analysis_window_s, target_column):
    labels = prepared["labels"]
    if labels.empty or labels.index.names != [*ROW_NAMES, "bin_start_s"] or not labels.index.is_unique:
        raise ValueError("Need unique full pseudobout/time observation keys.")
    width = prepared["settings"]["bin_width_s"]
    window_bin_offsets(analysis_window_s, width, "analysis_window_s")
    bounds = prepared["settings"]["binned_window_s"]
    if analysis_window_s[0] < bounds[0] - 1e-10 or analysis_window_s[1] > bounds[1] + 1e-10:
        raise ValueError("Analysis interval must lie inside the complete binned interval.")
    starts = labels.index.get_level_values("bin_start_s")
    selected = labels.loc[(starts >= analysis_window_s[0] - 1e-10)
                          & labels.bin_end_s.le(analysis_window_s[1] + 1e-10)]
    if selected.empty:
        raise ValueError("No complete bins in the analysis interval.")
    bins = np.sort(selected.index.get_level_values("bin_start_s").unique().to_numpy())
    expected = np.arange(round((analysis_window_s[1] - analysis_window_s[0]) / width)) * width + analysis_window_s[0]
    if len(bins) != len(expected) or not np.allclose(bins, expected, rtol=0, atol=1e-10):
        raise ValueError("The analysis interval needs every complete time bin.")
    if not np.allclose(selected.bin_end_s.to_numpy() - selected.index.get_level_values("bin_start_s"), width):
        raise ValueError("Observation bin bounds disagree with the bin width.")
    if not set(selected.index.get_level_values("condition")).issubset(CONDITIONS):
        raise ValueError("Only tracking/playback condition codes are supported.")
    targets = pd.to_numeric(selected[target_column], errors="raise")
    if not np.isfinite(targets.to_numpy()).all():
        raise ValueError("Every pseudobout needs a finite target speed.")
    if not targets.groupby(level=ROW_NAMES, sort=False).nunique().eq(1).all():
        raise ValueError("A pseudobout's target must remain constant across bins.")
    keys = selected.index.droplevel("bin_start_s").unique()
    for start in bins:
        part = selected.xs(start, level="bin_start_s")
        if len(part) != len(keys) or not keys.isin(part.index).all():
            raise ValueError("Every time bin needs the same complete pseudobout population.")
    if not prepared["data"] or len(prepared["neuron_axis"]) < 1:
        raise ValueError("Need at least one activity mode and neuron.")
    for data in prepared["data"].values():
        if (not data.index.equals(labels.index)
                or not data.columns.equals(prepared["neuron_axis"].index)
                or not np.isfinite(data.to_numpy(dtype=float)).all()):
            raise ValueError("Neural tables must be finite and aligned to all labels and neurons.")
    return selected, keys, bins


def fit_ridge_decoding(prepared, *, analysis_window_s=(-.5, 0), target_column="early_speed_median",
                       test_size=.2, n_repeats=50, inner_folds=5,
                       alphas=(.001, .01, .1, 1., 10., 100., 1000., 10000., 100000.),
                       random_state=42, progress=None):
    """Return scores, predictions and exact split/shuffle assignments.

    Each condition/mode/bin is fitted separately. Outer splits stratify saved
    target categories, not continuous speed values. Inner folds also preserve
    those categories. The shuffled model uses permuted TRAINING speeds only;
    test speeds are always original. Training scores evaluate the fitted labels
    (permuted for the null), while test scores always evaluate original labels.
    Repeats describe split variability, not independent experimental replicates.
    """
    for name, value, minimum in [("n_repeats", n_repeats, 1), ("inner_folds", inner_folds, 2),
                                  ("random_state", random_state, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if isinstance(test_size, (bool, np.bool_)) or not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction strictly between zero and one.")
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any() or len(np.unique(alphas)) != len(alphas):
        raise ValueError("Use a nonempty grid of unique, finite, positive ridge alphas.")
    selected, keys, bins = _validate_inputs(prepared, analysis_window_s, target_column)
    first = selected.xs(bins[0], level="bin_start_s").reindex(keys)
    scores, predictions, splits = [], [], []
    # Small, repeated fits are substantially faster with one BLAS thread.
    with threadpool_limits(limits=1):
        for condition in keys.get_level_values("condition").unique():
            condition_keys = keys[keys.get_level_values("condition") == condition]
            y = first.loc[condition_keys, target_column].to_numpy(dtype=float)
            categories = condition_keys.get_level_values("target_category").to_numpy()
            features = {(mode, start): data.xs(start, level="bin_start_s").reindex(condition_keys).to_numpy(dtype=float)
                        for mode, data in prepared["data"].items() for start in bins}
            for repeat in range(n_repeats):
                outer_seed, inner_seed, shuffle_seed = np.random.SeedSequence(
                    [int(random_state), int(condition), repeat]).generate_state(3).tolist()
                outer = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=outer_seed)
                train, test = next(outer.split(np.zeros(len(y)), categories))
                train, test = np.sort(train), np.sort(test)
                if pd.Series(categories[train]).value_counts().min() < inner_folds:
                    raise ValueError("Each training category needs at least inner_folds pseudobouts.")
                if len(test) < 2 or np.ptp(y[test]) == 0 or np.ptp(y[train]) == 0:
                    raise ValueError("Train and test targets need variation for meaningful R-squared.")
                inner = list(StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=inner_seed).split(
                    np.zeros(len(train)), categories[train]))
                permuted = np.random.default_rng(shuffle_seed).permutation(train)
                assignments = condition_keys.to_frame(index=False)
                assignments["repeat"] = repeat
                assignments["partition"] = "test"
                assignments.loc[train, "partition"] = "train"
                assignments["speed_true"] = y
                assignments["shuffled_training_speed"] = np.nan
                assignments.loc[train, "shuffled_training_speed"] = y[permuted]
                assignments["shuffle_source_target_category"] = pd.Series([None] * len(y), dtype=object)
                assignments["shuffle_source_pseudo_bout_id"] = pd.Series([None] * len(y), dtype=object)
                assignments.loc[train, "shuffle_source_target_category"] = categories[permuted]
                assignments.loc[train, "shuffle_source_pseudo_bout_id"] = condition_keys.get_level_values("pseudo_bout_id").to_numpy()[permuted]
                assignments["inner_validation_fold"] = -1
                for fold, (_, validation) in enumerate(inner):
                    assignments.loc[train[validation], "inner_validation_fold"] = fold
                assignments["outer_seed"], assignments["inner_seed"], assignments["shuffle_seed"] = outer_seed, inner_seed, shuffle_seed
                splits.append(assignments)
                for (mode, start), x in features.items():
                    end = float(start + prepared["settings"]["bin_width_s"])
                    for kind, training_y in [("real", y[train]), ("shuffled", y[permuted])]:
                        search = GridSearchCV(
                            make_pipeline(StandardScaler(), Ridge(solver="cholesky")),
                            {"ridge__alpha": alphas.tolist()}, scoring="neg_mean_absolute_error",
                            cv=inner, refit=True, n_jobs=1, error_score="raise",
                        ).fit(x[train], training_y)
                        alpha = float(search.best_params_["ridge__alpha"])
                        common = dict(repeat=repeat, condition=int(condition), condition_name=CONDITIONS[condition],
                                      mode=mode, bin_start_s=float(start), bin_end_s=end, fit_kind=kind)
                        for partition, positions, scored_y in [("train", train, training_y), ("test", test, y[test])]:
                            predicted = search.predict(x[positions])
                            dummy = np.full(len(positions), training_y.mean())
                            scores.append(dict(**common, partition=partition, alpha=alpha,
                                alpha_at_grid_edge=bool(alpha in [alphas.min(), alphas.max()]),
                                inner_cv_mae=float(-search.best_score_),
                                mae=float(mean_absolute_error(scored_y, predicted)),
                                r2=float(r2_score(scored_y, predicted)),
                                dummy_mae=float(mean_absolute_error(scored_y, dummy)),
                                dummy_r2=float(r2_score(scored_y, dummy)),
                                n_train=len(train), n_test=len(test), n_neurons=x.shape[1]))
                            table = condition_keys[positions].to_frame(index=False)
                            for name, value in common.items():
                                table[name] = value
                            table["partition"] = partition
                            table["speed_true"], table["speed_scored"], table["speed_predicted"] = y[positions], scored_y, predicted
                            predictions.append(table)
                if progress is not None:
                    progress(f"{CONDITIONS[condition]}: split {repeat + 1}/{n_repeats}")
    settings = dict(analysis_window_s=list(analysis_window_s), target_column=target_column,
                    test_size=float(test_size), n_repeats=int(n_repeats), inner_folds=int(inner_folds),
                    alphas=alphas.tolist(), random_state=int(random_state), standardize_neurons=True,
                    inner_selection="minimum_mean_validation_MAE", shuffle="training_speeds_within_condition",
                    train_score_target="fitted_training_labels", test_score_target="original_test_speeds")
    return dict(scores=pd.DataFrame(scores), predictions=pd.concat(predictions, ignore_index=True),
                splits=pd.concat(splits, ignore_index=True), neuron_axis=prepared["neuron_axis"].copy(),
                settings=settings, preparation_settings=prepared["settings"].copy())


def run_ridge_decoding(prepared, *, output_root, source_sha256, progress=None, **fit_settings):
    """Save/reuse a checksummed run bound to features, labels, code and sources."""
    # Resolve defaults before hashing: omitted and explicitly supplied defaults agree.
    from inspect import signature
    bound = signature(fit_ridge_decoding).bind(prepared, **fit_settings)
    bound.apply_defaults()
    resolved = {key: value for key, value in bound.arguments.items() if key not in ("prepared", "progress")}
    fingerprints = {}
    for mode, data in prepared["data"].items():
        fingerprints[mode] = hashlib.sha256(np.ascontiguousarray(data.to_numpy()).tobytes()).hexdigest()
    for name in ("labels", "neuron_axis"):
        fingerprints[name] = hashlib.sha256(pd.util.hash_pandas_object(prepared[name], index=True).to_numpy().tobytes()).hexdigest()
    identity = dict(schema_version=1, source_sha256=source_sha256, prepared_sha256=fingerprints,
                    preparation=prepared["settings"], fit_settings=resolved,
                    feature_columns={mode: data.columns.tolist() for mode, data in prepared["data"].items()},
                    implementation_sha256=sha256_file(Path(__file__)),
                    preparation_implementation_sha256=sha256_file(Path(__file__).with_name("pseudopopulation_latent.py")),
                    versions={name: version(name) for name in ("numpy", "pandas", "scikit-learn")})
    identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    width = prepared["settings"]["bin_width_s"]
    window = resolved["analysis_window_s"]
    output_root = Path(output_root).resolve()
    destination = output_root / f"ridge_{width * 1000:g}ms__window{window[0]:g}_{window[1]:g}__{digest}"
    output_names = {"ridge_results.pkl", "scores.csv", "parameters.json"}
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest["identity"] != identity or set(manifest["output_sha256"]) != output_names:
            raise ValueError("Existing ridge run has a different or incomplete identity; refusing to overwrite.")
        for name, expected in manifest["output_sha256"].items():
            if sha256_file(destination / name) != expected:
                raise ValueError("Existing ridge run is corrupt; refusing to overwrite.")
        return dict(bundle=pd.read_pickle(destination / "ridge_results.pkl"), output_dir=destination, reused=True)
    bundle = fit_ridge_decoding(prepared, progress=progress, **resolved)
    output_root.mkdir(parents=True, exist_ok=True)
    stage = output_root / f".ridge_stage_{uuid4().hex}"
    if stage.resolve().parent != output_root or destination.resolve().parent != output_root:
        raise ValueError("Ridge output escaped its requested root.")
    stage.mkdir()
    try:
        pd.to_pickle(bundle, stage / "ridge_results.pkl", protocol=5)
        bundle["scores"].to_csv(stage / "scores.csv", index=False)
        parameters = dict(identity=identity, configuration_id=digest,
                          created_at_utc=datetime.now(timezone.utc).isoformat())
        (stage / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
        manifest = dict(identity=identity, output_sha256={name: sha256_file(stage / name) for name in sorted(output_names)})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, destination)
    finally:
        if stage.exists():
            if stage.resolve().parent != output_root:
                raise ValueError("Refusing cleanup outside ridge output root.")
            shutil.rmtree(stage)
    return dict(bundle=bundle, output_dir=destination, reused=False)


def plot_ridge_pairs(scores, *, bin_start_s, partition="test"):
    """All paired repeat scores and shuffle improvements for four analysis groups."""
    import matplotlib.pyplot as plt

    rows = scores.loc[scores.partition.eq(partition) & np.isclose(scores.bin_start_s, bin_start_s)]
    if rows.empty:
        raise ValueError("No scores for the requested bin/partition.")
    groups = list(rows[["condition", "mode"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
    labels = [f"{CONDITIONS[c]}\n{m.replace('_', ' ')}" for c, m in groups]
    for r, metric in enumerate(("mae", "r2")):
        for j, (condition, mode) in enumerate(groups):
            part = rows.loc[rows.condition.eq(condition) & rows["mode"].eq(mode)]
            pairs = part.pivot(index="repeat", columns="fit_kind", values=metric)
            if pairs[["real", "shuffled"]].isna().any().any():
                raise ValueError("Every repeat needs a complete real/shuffled pair.")
            jitter = np.linspace(-.08, .08, len(pairs))
            for offset, (_, pair) in zip(jitter, pairs.iterrows()):
                axes[r, 0].plot([j-.18+offset, j+.18+offset], [pair.real, pair.shuffled], color=".75", lw=.6, alpha=.5)
            for shift, kind, color in [(-.18, "real", "#2878B5"), (.18, "shuffled", ".55")]:
                axes[r, 0].scatter(j+shift+jitter, pairs[kind], color=color, s=14, alpha=.65,
                                   label=kind.title() if j == 0 else None)
                axes[r, 0].plot([j+shift-.1, j+shift+.1], [pairs[kind].mean()]*2, color=color, lw=2)
            improvement = pairs.shuffled-pairs.real if metric == "mae" else pairs.real-pairs.shuffled
            axes[r, 1].scatter(j+jitter, improvement, color="#2878B5", alpha=.65, s=14)
            axes[r, 1].plot([j-.12, j+.12], [improvement.mean()]*2, color="black", lw=2)
        for ax in axes[r]:
            ax.set_xticks(range(len(groups)), labels, fontsize=9)
        axes[r, 0].set_ylabel("MAE (position units/s)" if metric == "mae" else "R-squared")
        axes[r, 0].legend()
        axes[r, 1].set_ylabel("Shuffle MAE − real MAE" if metric == "mae" else "Real R-squared − shuffle R-squared")
        axes[r, 1].axhline(0, color=".5", ls="--", lw=1)
        axes[r, 1].set_title("Improvement over shuffle: positive is better")
    axes[1, 0].axhline(0, color=".5", ls="--", lw=1)
    end = rows.bin_end_s.iloc[0]
    fig.suptitle(f"{partition.title()} ridge scores | [{bin_start_s:g}, {end:g}) s | one pair per repeated split")
    return fig, axes


def plot_ridge_timecourses(scores, *, partition="test"):
    """Mean and 16–84% repeat range; this is split variability, not a confidence interval."""
    import matplotlib.pyplot as plt

    rows = scores.loc[scores.partition.eq(partition)].copy()
    rows["bin_center_s"] = (rows.bin_start_s + rows.bin_end_s) / 2
    conditions = list(rows.condition.unique())
    fig, axes = plt.subplots(2, len(conditions), squeeze=False, figsize=(7*len(conditions), 7), layout="constrained")
    for c, condition in enumerate(conditions):
        selected = rows.loc[rows.condition.eq(condition)]
        for r, metric in enumerate(("mae", "r2")):
            for mode in selected["mode"].unique():
                for kind in ("real", "shuffled"):
                    part = selected.loc[selected["mode"].eq(mode) & selected.fit_kind.eq(kind)]
                    curve = part.groupby("bin_center_s")[metric].agg(mean="mean", low=lambda x: x.quantile(.16), high=lambda x: x.quantile(.84))
                    color = ("red" if condition == 0 else "black") if kind == "real" else ".6"
                    style = "-" if mode == "raw" else "--"
                    axes[r, c].plot(curve.index, curve["mean"], style, marker="o", color=color,
                                    label=f"{mode.replace('_', ' ')} | {kind}")
                    axes[r, c].fill_between(curve.index, curve.low, curve.high, color=color, alpha=.1)
            axes[r, c].axvline(0, color=".5", lw=1)
            if metric == "r2":
                axes[r, c].axhline(0, color=".5", ls=":", lw=1)
            axes[r, c].set(title=CONDITIONS[condition], xlabel="Time from movement onset (s)",
                            ylabel="MAE (position units/s)" if metric == "mae" else "R-squared")
            axes[r, c].legend(fontsize=8)
    fig.suptitle(f"{partition.title()} decoding | mean and 16–84% range across repeated splits")
    return fig, axes
