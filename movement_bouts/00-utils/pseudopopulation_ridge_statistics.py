"""R2 permutation tests: compute in memory; the notebook saves final results."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pseudopopulation_matching import CONDITIONS
from pseudopopulation_ridge import _validate_inputs

CELL_KEY = ["condition", "mode", "bin_start_s"]


def _score(groups, settings, permutation_id):
    """One target assignment shared across modes, bins and train/test splits."""
    scores = []
    for group in groups:
        order = np.arange(len(group["speed"]))
        if permutation_id >= 0:
            rng = np.random.default_rng(np.random.SeedSequence(
                [settings["permutation_seed"], group["condition"], permutation_id]))
            order = rng.permutation(order)
        speed, category = group["speed"][order], group["category"][order]
        for repeat in range(settings["n_splits"]):
            outer_seed, inner_seed, _ = np.random.SeedSequence(
                [settings["random_state"], group["condition"], repeat]).generate_state(3).tolist()
            train, test = next(StratifiedShuffleSplit(n_splits=1, test_size=settings["test_size"],
                random_state=outer_seed).split(np.zeros(len(speed)), category))
            train, test = np.sort(train), np.sort(test)
            if pd.Series(category[train]).value_counts().min() < settings["inner_folds"]:
                raise ValueError("Every training category needs at least inner_folds bouts.")
            if len(test) < 2 or np.ptp(speed[test]) == 0 or np.ptp(speed[train]) == 0:
                raise ValueError("Training and test speeds must vary to calculate R2.")
            inner = list(StratifiedKFold(n_splits=settings["inner_folds"], shuffle=True, random_state=inner_seed).split(
                np.zeros(len(train)), category[train]))
            for (mode, start), activity in group["responses"].items():
                model = GridSearchCV(make_pipeline(StandardScaler(), Ridge(solver="cholesky")),
                    {"ridge__alpha": settings["alphas"]}, scoring="neg_mean_absolute_error",
                    cv=inner, refit=True, n_jobs=1, error_score="raise").fit(activity[train], speed[train])
                value = r2_score(speed[test], model.predict(activity[test]))
                if not np.isfinite(value):
                    raise ValueError("Nonfinite held-out R2.")
                scores.append(dict(condition=group["condition"], mode=mode, bin_start_s=start,
                                   repeat=repeat, r2=float(value), alpha=float(model.best_params_["ridge__alpha"])))
    return pd.DataFrame(scores)


def r2_pvalues(observed, null):
    """One-sided +1 p-values; maximum-R2 correction across all supplied cells."""
    observed, null = np.asarray(observed, dtype=float), np.asarray(null, dtype=float)
    if (observed.ndim != 1 or null.ndim != 2 or not len(null) or null.shape[1] != len(observed)
            or not np.isfinite(observed).all() or not np.isfinite(null).all()):
        raise ValueError("Need finite observed cells and a nonempty permutation-by-cell null matrix.")
    result = pd.DataFrame({"observed_r2": observed, "null_mean": null.mean(axis=0)})
    result["null_low"], result["null_high"] = np.quantile(null, [.025, .975], axis=0)
    result["p_uncorrected"] = (1+(null >= observed).sum(axis=0))/(len(null)+1)
    result["p_corrected"] = (1+(null.max(axis=1)[:, None] >= observed).sum(axis=0))/(len(null)+1)
    result["significant"] = result.p_corrected.le(.05)
    return result


def compute_ridge_statistics(prepared, *, analysis_window_s=(-.5, 0), target_column="early_speed_median",
                              n_splits=50, n_permutations=999, test_size=.2, inner_folds=5,
                              alphas=(.001, .01, .1, 1., 10., 100., 1000., 10000., 100000.),
                              random_state=42, permutation_seed=2026, progress=print):
    """Compute observed mean held-out R2 and complete permuted null curves.

    No file operations or saved execution state. Each permutation reassigns
    speed AND its category within condition, across both speed categories,
    consistently across bins/modes and BOTH train/test. Splitter rules/seeds
    stay fixed. All scaling and alpha selection use training data only.
    Inference assumes exchangeability within condition on this fixed population.
    """
    for name, value, minimum in [("n_splits", n_splits, 1), ("n_permutations", n_permutations, 1),
                                  ("inner_folds", inner_folds, 2), ("random_state", random_state, 0),
                                  ("permutation_seed", permutation_seed, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any() or len(set(alphas)) != len(alphas):
        raise ValueError("Use unique finite positive alphas.")
    labels, keys, bins = _validate_inputs(prepared, analysis_window_s, target_column)
    first = labels.xs(bins[0], level="bin_start_s").reindex(keys)
    settings = dict(analysis_window_s=list(analysis_window_s), target_column=target_column, n_splits=int(n_splits),
        n_permutations=int(n_permutations), test_size=float(test_size), inner_folds=int(inner_folds),
        alphas=alphas.tolist(), random_state=int(random_state), permutation_seed=int(permutation_seed))
    groups = []
    for condition in keys.get_level_values("condition").unique():
        group_keys = keys[keys.get_level_values("condition") == condition]
        groups.append(dict(condition=int(condition),
            speed=first.loc[group_keys, target_column].to_numpy(dtype=float),
            category=group_keys.get_level_values("target_category").to_numpy(),
            responses={(mode, float(start)): data.xs(start, level="bin_start_s").reindex(group_keys).to_numpy(dtype=float)
                       for mode, data in prepared["data"].items() for start in bins}))
    with threadpool_limits(limits=1):
        if progress:
            progress("Computing real-data R2...")
        observed_scores = _score(groups, settings, -1)
        observed = observed_scores.groupby(CELL_KEY, sort=False).r2.mean()
        null = []
        for permutation_id in range(n_permutations):
            scores = _score(groups, settings, permutation_id)
            curve = scores.groupby(CELL_KEY, sort=False).r2.mean().reindex(observed.index)
            null.append(curve.to_numpy())
            if progress:
                progress(f"Permutation {permutation_id+1}/{n_permutations}")
    null = np.stack(null)
    summary = r2_pvalues(observed.to_numpy(), null)
    summary.index = observed.index
    summary["bin_end_s"] = summary.index.get_level_values("bin_start_s") + prepared["settings"]["bin_width_s"]
    return dict(summary=summary, observed_scores=observed_scores,
                null_curves=pd.DataFrame(null, index=pd.Index(range(n_permutations), name="permutation_id"),
                                         columns=observed.index), settings=settings,
                preparation_settings=prepared["settings"].copy())


def plot_ridge_statistics(result):
    """Real/null R2 curves and corrected significance lanes per activity mode."""
    import matplotlib.pyplot as plt
    rows = result["summary"].reset_index()
    conditions = list(rows.condition.unique())
    fig, axes = plt.subplots(2, len(conditions), squeeze=False, sharex="col", figsize=(7*len(conditions), 6),
                            gridspec_kw={"height_ratios": [5, 1]}, layout="constrained")
    for c, condition in enumerate(conditions):
        part = rows.loc[rows.condition.eq(condition)]
        modes = list(part["mode"].unique())
        color = "red" if condition == 0 else "black"
        for lane, mode in enumerate(modes):
            curve = part.loc[part["mode"].eq(mode)].sort_values("bin_start_s")
            x = (curve.bin_start_s+curve.bin_end_s)/2
            style = "-" if mode == "raw" else "--"
            label = mode.replace("_", " ")
            axes[0, c].plot(x, curve.observed_r2, style, color=color, lw=2, marker="o", ms=3, label=f"{label} | real")
            axes[0, c].plot(x, curve.null_mean, style, color=".6", lw=2, marker="o", ms=3, label=f"{label} | null")
            axes[0, c].fill_between(x, curve.null_low, curve.null_high, color=".6", alpha=.1)
            significant = curve.significant.to_numpy()
            axes[1, c].scatter(x[significant], np.full(significant.sum(), lane), color=color,
                                marker="o" if mode == "raw" else "s", s=30)
        axes[0, c].set(title=CONDITIONS[condition], ylabel="Mean held-out R-squared")
        axes[0, c].axhline(0, color=".5", ls=":", lw=1)
        legend = axes[0, c].legend(fontsize=9, handlelength=4.5)
        for handle in legend.get_lines():
            handle.set_linewidth(2.5)
            handle.set_marker("")
        axes[1, c].set(yticks=range(len(modes)), yticklabels=[m.replace("_", " ") for m in modes],
            ylim=(-.6, len(modes)-.4), xlabel="Time from movement onset (s)", title="Max-corrected p <= 0.05")
        for ax in axes[:, c]:
            ax.axvline(0, color=".5", lw=1)
    fig.suptitle(f"R2 permutation tests | {result['settings']['n_permutations']} permutations\n"
                 "Shading: pointwise 95% null range, not a confidence interval")
    return fig, axes
