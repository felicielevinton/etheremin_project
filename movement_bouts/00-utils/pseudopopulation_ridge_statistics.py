"""R2 permutation tests: compute in memory; the notebook saves final results."""

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pseudopopulation_matching import CONDITIONS
from pseudopopulation_ridge import _validate_inputs

CELL_KEY = ["condition", "mode", "bin_start_s"]


def _ridge_cv_fit(activity, speed, inner, alphas):
    """Share training-fold scaling and eigendecomposition across all alphas.

    This evaluates the same unweighted mean of inner-fold validation MAEs as
    GridSearchCV. Each fold fits its own scaler; the final sklearn Ridge/scaler
    are refitted on outer training rows only. Numerically ambiguous alpha
    comparisons use the original grid search to preserve its tie handling.
    """
    alphas = np.asarray(alphas, dtype=float)
    errors = np.zeros(len(alphas))
    for fit, validation in inner:
        scaler = StandardScaler().fit(activity[fit])
        train = scaler.transform(activity[fit])
        validate = scaler.transform(activity[validation])
        # Match Ridge's intercept centering after StandardScaler's transform.
        offset = train.mean(axis=0)
        train, validate = train-offset, validate-offset
        mean_speed = speed[fit].mean()
        target = speed[fit]-mean_speed
        if train.shape[1] > train.shape[0]:
            values, vectors = eigh(train @ train.T, check_finite=False)
            coefficients = vectors @ ((vectors.T @ target)[:, None]
                                      / (np.maximum(values, 0)[:, None]+alphas[None, :]))
            predicted = (validate @ train.T) @ coefficients + mean_speed
        else:
            values, vectors = eigh(train.T @ train, check_finite=False)
            coefficients = vectors @ ((vectors.T @ (train.T @ target))[:, None]
                                      / (np.maximum(values, 0)[:, None]+alphas[None, :]))
            predicted = validate @ coefficients + mean_speed
        errors += np.abs(speed[validation, None]-predicted).mean(axis=0)
    mean_mae = errors/len(inner)
    ranked = np.sort(mean_mae)
    ambiguous = (len(ranked) > 1 and ranked[1]-ranked[0] <= 1e-10*max(1., abs(ranked[0])))
    if ambiguous or not np.isfinite(mean_mae).all():
        reference = GridSearchCV(make_pipeline(StandardScaler(), Ridge(solver="cholesky")),
            {"ridge__alpha": alphas.tolist()}, scoring="neg_mean_absolute_error",
            cv=inner, refit=True, n_jobs=1, error_score="raise").fit(activity, speed)
        return (reference.best_estimator_.named_steps["standardscaler"],
                reference.best_estimator_.named_steps["ridge"],
                -reference.cv_results_["mean_test_score"])
    best_alpha = float(alphas[np.argmin(mean_mae)])
    scaler = StandardScaler().fit(activity)
    model = Ridge(alpha=best_alpha, solver="cholesky").fit(scaler.transform(activity), speed)
    return scaler, model, mean_mae


def _ridge_cv_predict(activity, speed, test_activity, inner, alphas):
    scaler, model, mean_mae = _ridge_cv_fit(activity, speed, inner, alphas)
    return float(model.alpha), model.predict(scaler.transform(test_activity)), mean_mae


def _score(groups, settings, permutation_id, neuron_positions=None):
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
                if neuron_positions is not None:
                    activity = activity[:, neuron_positions[repeat]]
                best_alpha, predicted, _ = _ridge_cv_predict(
                    activity[train], speed[train], activity[test], inner, settings["alphas"])
                value = r2_score(speed[test], predicted)
                if not np.isfinite(value):
                    raise ValueError("Nonfinite held-out R2.")
                scores.append(dict(condition=group["condition"], mode=mode, bin_start_s=start,
                                   repeat=repeat, r2=float(value), alpha=best_alpha))
                if settings.get("record_mae", False):
                    scores[-1]["mae"] = float(np.abs(speed[test]-predicted).mean())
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
                              random_state=42, permutation_seed=2026,
                              neuron_columns_by_repeat=None, record_mae=False, progress=print):
    """Compute observed mean held-out R2 and complete permuted null curves.

    No file operations or saved execution state. Each permutation reassigns
    speed AND its category within condition, across both speed categories,
    consistently across bins/modes and BOTH train/test. Splitter rules/seeds
    stay fixed. All scaling and alpha selection use training data only.
    Inference assumes exchangeability within condition on this fixed population.
    Optional neuron-column labels (repeat x neuron) select a fixed subset per
    repeat, shared across conditions, modes, bins and all target assignments.
    record_mae also retains held-out MAE per real split and mean MAE per
    permutation/cell, without adding significance tests or model fits.
    n_permutations=None runs only the observed fits.
    """
    for name, value, minimum in [("n_splits", n_splits, 1), ("n_permutations", n_permutations, 1),
                                  ("inner_folds", inner_folds, 2), ("random_state", random_state, 0),
                                  ("permutation_seed", permutation_seed, 0)]:
        if name == "n_permutations" and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    n_permutations = 0 if n_permutations is None else n_permutations
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    if not isinstance(record_mae, (bool, np.bool_)):
        raise ValueError("record_mae must be boolean.")
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any() or len(set(alphas)) != len(alphas):
        raise ValueError("Use unique finite positive alphas.")
    labels, keys, bins = _validate_inputs(prepared, analysis_window_s, target_column)
    neuron_positions = None
    if neuron_columns_by_repeat is not None:
        columns = np.asarray(neuron_columns_by_repeat)
        if columns.ndim != 2 or columns.shape[0] != n_splits or columns.shape[1] < 1:
            raise ValueError("Neuron selections need n_splits rows and at least one neuron per row.")
        axis = prepared["neuron_axis"].index
        if not axis.is_unique:
            raise ValueError("Neuron-column labels must be unique.")
        neuron_positions = np.array([axis.get_indexer(row) for row in columns])
        if (neuron_positions < 0).any() or any(len(set(row)) != len(row) for row in neuron_positions):
            raise ValueError("Each neuron selection needs distinct, existing neuron-column labels.")
    first = labels.xs(bins[0], level="bin_start_s").reindex(keys)
    settings = dict(analysis_window_s=list(analysis_window_s), target_column=target_column, n_splits=int(n_splits),
        n_permutations=int(n_permutations), test_size=float(test_size), inner_folds=int(inner_folds),
        alphas=alphas.tolist(), random_state=int(random_state), permutation_seed=int(permutation_seed),
        alpha_search="shared_fold_eigendecomposition_with_gridsearch_tie_fallback")
    if record_mae:
        settings["record_mae"] = True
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
        observed_scores = _score(groups, settings, -1, neuron_positions)
        observed = observed_scores.groupby(CELL_KEY, sort=False).r2.mean()
        null = []
        null_mae = []
        for permutation_id in range(n_permutations):
            scores = _score(groups, settings, permutation_id, neuron_positions)
            curve = scores.groupby(CELL_KEY, sort=False).r2.mean().reindex(observed.index)
            null.append(curve.to_numpy())
            if record_mae:
                null_mae.append(scores.groupby(CELL_KEY, sort=False).mae.mean().reindex(observed.index).to_numpy())
            if progress:
                progress(f"Permutation {permutation_id+1}/{n_permutations}")
    if n_permutations:
        null = np.stack(null)
        summary = r2_pvalues(observed.to_numpy(), null).set_axis(observed.index)
    else:
        summary = observed.rename("observed_r2").to_frame()
    summary["bin_end_s"] = summary.index.get_level_values("bin_start_s") + prepared["settings"]["bin_width_s"]
    result = dict(summary=summary, observed_scores=observed_scores,
                null_curves=pd.DataFrame(null, index=pd.Index(range(n_permutations), name="permutation_id"),
                                         columns=observed.index), settings=settings,
                preparation_settings=prepared["settings"].copy())
    if neuron_positions is not None:
        result["neuron_columns_by_repeat"] = pd.DataFrame(
            columns, index=pd.Index(range(n_splits), name="repeat"))
    if record_mae:
        summary["observed_mae"] = observed_scores.groupby(CELL_KEY, sort=False).mae.mean()
        if n_permutations:
            null_mae = np.stack(null_mae)
            summary["null_mae_mean"] = null_mae.mean(axis=0)
            summary["null_mae_low"], summary["null_mae_high"] = np.quantile(null_mae, [.025, .975], axis=0)
        result["null_mae_curves"] = pd.DataFrame(null_mae,
            index=result["null_curves"].index, columns=observed.index)
    return result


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


def corrected_resampled_r2(scores, *, alpha=.05):
    """Approximate one-sided Nadeau-Bengio test on saved real/shuffle pairs.

    Standard error = sqrt((1/n_splits + n_test/n_train) * sample_variance).
    Holm correction spans every condition/mode/bin in this input. This tests
    average improvement over shuffled-label training, not a whole-analysis
    permutation null or independent animal replication.
    """
    from scipy.stats import t, skew

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    rows = scores.loc[scores.partition.eq("test") & scores.fit_kind.isin(["real", "shuffled"])].copy()
    key = [*CELL_KEY, "repeat"]
    if rows.empty or rows.duplicated([*key, "fit_kind"]).any():
        raise ValueError("Need unique real/shuffled test scores for each split and cell.")
    fields = ["n_train", "n_test", "bin_end_s"]
    if not rows.groupby(key)[fields].nunique(dropna=False).eq(1).all().all():
        raise ValueError("Real/shuffled pairs have different sample counts or bin bounds.")
    pairs = rows.pivot(index=key, columns="fit_kind", values="r2")
    if not {"real", "shuffled"}.issubset(pairs.columns) or pairs[["real", "shuffled"]].isna().any().any():
        raise ValueError("Every split needs both real and shuffled scores.")
    pairs = pairs.join(rows.drop_duplicates(key).set_index(key)[fields])
    if not np.isfinite(pairs.to_numpy(dtype=float)).all() or pairs[["n_train", "n_test"]].le(0).any().any():
        raise ValueError("Scores, bin bounds and positive sample counts must be finite.")
    pairs["difference"] = pairs.real - pairs.shuffled
    records = []
    for cell, group in pairs.groupby(level=CELL_KEY, sort=False):
        n = len(group)
        if n < 2 or group[fields].nunique().gt(1).any():
            raise ValueError("Each cell needs >=2 paired splits with fixed sample counts and bin bounds.")
        d = group.difference.to_numpy()
        mean, sd = float(d.mean()), float(d.std(ddof=1))
        ratio = float(group.n_test.iloc[0] / group.n_train.iloc[0])
        se = sd * np.sqrt(1/n + ratio)
        statistic = mean/se if se > 0 else (0. if mean == 0 else np.nan)
        pvalue = float(t.sf(statistic, df=n-1)) if se > 0 else (1. if mean == 0 else np.nan)
        records.append(dict(zip(CELL_KEY, cell), n_splits=n, n_train=int(group.n_train.iloc[0]),
            n_test=int(group.n_test.iloc[0]), bin_end_s=float(group.bin_end_s.iloc[0]),
            mean_real_r2=float(group.real.mean()), mean_shuffled_r2=float(group.shuffled.mean()),
            mean_difference=mean, sd_difference=sd, se_naive=sd/np.sqrt(n), se_corrected=se,
            se_inflation=float(np.sqrt(1+n*ratio)), t_statistic=statistic, degrees_of_freedom=n-1,
            difference_skew=float(skew(d, bias=False)) if sd > 0 and n > 2 else np.nan,
            p_uncorrected=pvalue))
    summary = pd.DataFrame(records).set_index(CELL_KEY)
    # Undefined constant-difference tests remain in the declared family conservatively.
    values = summary.p_uncorrected.fillna(1).to_numpy()
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(values)-np.arange(len(values)))*values[order]))
    summary["p_corrected"] = np.where(summary.p_uncorrected.notna(), adjusted, np.nan)
    summary["significant"] = summary.p_corrected.le(alpha)
    return dict(summary=summary, paired_scores=pairs,
                settings=dict(test="Nadeau-Bengio corrected resampled t", alternative="greater",
                              correction="Holm across all supplied conditions/modes/bins", alpha=float(alpha)))


def plot_corrected_resampled_r2(result):
    """Saved real/shuffled means, split ranges and Holm-corrected significance."""
    import matplotlib.pyplot as plt

    rows = result["summary"].reset_index()
    pairs = result["paired_scores"]
    conditions = list(rows.condition.unique())
    fig, axes = plt.subplots(2, len(conditions), squeeze=False, sharex="col", figsize=(7*len(conditions), 6),
                            gridspec_kw={"height_ratios": [5, 1]}, layout="constrained")
    for c, condition in enumerate(conditions):
        selected = rows.loc[rows.condition.eq(condition)]
        modes = [mode for mode in ("raw", "baseline_subtracted") if mode in selected["mode"].unique()]
        color = "red" if condition == 0 else "black"
        for lane, mode in enumerate(modes):
            curve = selected.loc[selected["mode"].eq(mode)].sort_values("bin_start_s")
            x = (curve.bin_start_s+curve.bin_end_s)/2
            style = "-" if mode == "raw" else "--"
            values = pairs.xs((condition, mode), level=["condition", "mode"])
            for kind, mean_column, line_color in [("real", "mean_real_r2", color),
                                                   ("shuffled", "mean_shuffled_r2", ".6")]:
                grouped = values[kind].groupby(level="bin_start_s")
                low = grouped.quantile(.16).reindex(curve.bin_start_s).to_numpy()
                high = grouped.quantile(.84).reindex(curve.bin_start_s).to_numpy()
                axes[0, c].plot(x, curve[mean_column], style, color=line_color, lw=2, marker="o", ms=3,
                                label=f"{mode.replace('_', ' ')} | {kind}")
                axes[0, c].fill_between(x, low, high, color=line_color, alpha=.1)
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
            ylim=(-.6, len(modes)-.4), xlabel="Time from movement onset (s)",
            title=f"Holm-corrected p <= {result['settings']['alpha']:g}")
        for ax in axes[:, c]:
            ax.axvline(0, color=".5", lw=1)
    fig.suptitle("Corrected resampled paired t-test (approximate)\nShading: 16-84% range across splits, not a confidence interval")
    return fig, axes
