"""Naive/experienced decoding with one fixed, equal-size population per group."""

import numpy as np
import pandas as pd

from pseudopopulation_matching import CONDITIONS, ROW_NAMES
from pseudopopulation_psth import summarize_pseudobout_speed
from pseudopopulation_ridge_statistics import CELL_KEY, compute_ridge_statistics

EXPERIENCE_GROUPS = ("Naive", "Experienced")
EXPERIENCE_COLORS = {"Naive": "#159F95", "Experienced": "#FF7F2A"}


def select_experience_neurons(neuron_axis, *, neuron_seed=42):
    """Use all experienced neurons; draw the same number of naive neurons ONCE.

    Collection session indices 0..5 correspond to sessions 1..6 (Naive),
    6..11 to sessions 7..12 (Experienced); later sessions are outside scope.
    Selection uses IDs/metadata only and preserves original feature order.
    """
    if isinstance(neuron_seed, (bool, np.bool_)) or not isinstance(neuron_seed, (int, np.integer)) or neuron_seed < 0:
        raise ValueError("neuron_seed must be a nonnegative integer.")
    if (neuron_axis.empty or not neuron_axis.index.is_unique or neuron_axis.index.name != "neuron_column"
            or neuron_axis.neuron_id.isna().any() or not neuron_axis.neuron_id.is_unique):
        raise ValueError("Need unique neuron-column labels and unique, nonmissing neuron IDs.")
    sessions = pd.to_numeric(neuron_axis["session"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(sessions).all() or (sessions < 0).any() or (sessions != np.floor(sessions)).any():
        raise ValueError("Source session indices must be finite nonnegative integers.")
    inventory = neuron_axis.copy()
    inventory["experience"] = np.select([sessions < 6, sessions < 12],
                                         EXPERIENCE_GROUPS, default="Outside sessions 1-12")
    naive = np.flatnonzero(sessions < 6)
    experienced = np.flatnonzero((sessions >= 6) & (sessions < 12))
    if len(experienced) == 0 or len(naive) < len(experienced):
        raise ValueError("Need experienced neurons and at least as many naive neurons to retain all experienced units.")
    rng = np.random.default_rng(int(neuron_seed))
    selected_naive = np.sort(rng.choice(naive, size=len(experienced), replace=False))
    inventory["selected"] = False
    inventory.loc[inventory.index[np.r_[selected_naive, experienced]], "selected"] = True
    selections = inventory.loc[inventory.selected].reset_index()
    return inventory, selections


def experience_speed_filter(source_metadata, selections, speed_metadata, *, max_median_error=None,
                            max_speed_iqr=None):
    """Return one inclusion decision per pseudobout shared by both cohorts."""
    if max_median_error is None and max_speed_iqr is None:
        raise ValueError("Set at least one speed cutoff when enabling the filter.")
    for name, value in [("max_median_error", max_median_error), ("max_speed_iqr", max_speed_iqr)]:
        if value is not None and (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, float, np.integer, np.floating)) or
                not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a nonnegative finite number or None.")

    target = speed_metadata.set_index(ROW_NAMES)["early_speed_median"]
    errors, iqrs = {}, {}
    for name in EXPERIENCE_GROUPS:
        sessions = selections.loc[selections.experience.eq(name), "idx"].unique()
        cohort = summarize_pseudobout_speed(source_metadata.loc[source_metadata.idx.isin(sessions)],
            expected_keys=speed_metadata, session_indices=sessions)
        errors[name] = cohort.speed_median.sub(target).abs()
        iqrs[name] = cohort.speed_q75.sub(cohort.speed_q25)

    rows = target.to_frame()
    rows["max_median_error"] = pd.DataFrame(errors).max(axis=1)
    rows["max_speed_iqr"] = pd.DataFrame(iqrs).max(axis=1)
    rows["median_fails"] = rows.max_median_error.gt(np.inf if max_median_error is None else max_median_error)
    rows["iqr_fails"] = rows.max_speed_iqr.gt(np.inf if max_speed_iqr is None else max_speed_iqr)
    rows["kept"] = ~(rows.median_fails | rows.iqr_fails)
    return rows


def compute_experience_ridge_statistics(prepared, *, n_splits=50, n_permutations=200,
                                      neuron_seed=42, analysis_window_s=(-1., 1.),
                                      target_column="early_speed_median", test_size=.2,
                                      inner_folds=5,
                                      alphas=(.001, .01, .1, 1., 10., 100., 1000., 10000., 100000.),
                                      random_state=42, permutation_seed=2026, progress=print):
    """Shared seeded bout splits/permutations; separate R2 correction per experience.

    No neuron resampling between repetitions. Original pseudobouts and their
    full-population speed targets are unchanged. Record MAE without testing it.
    """
    inventory, selections = select_experience_neurons(prepared["neuron_axis"], neuron_seed=neuron_seed)
    results = {}
    for name in EXPERIENCE_GROUPS:
        columns = selections.loc[selections.experience.eq(name), "neuron_column"].to_numpy()
        subset = {**prepared, "neuron_axis": prepared["neuron_axis"].loc[columns],
                  "data": {mode: data.loc[:, columns] for mode, data in prepared["data"].items()}}
        if progress:
            progress(f"{name}: {len(columns)} fixed neurons; {n_splits} train/test splits")
        result = compute_ridge_statistics(subset,
            analysis_window_s=analysis_window_s, target_column=target_column,
            n_splits=n_splits, n_permutations=n_permutations,
            test_size=test_size, inner_folds=inner_folds, alphas=alphas,
            random_state=random_state, permutation_seed=permutation_seed, record_mae=True,
            progress=(lambda message, name=name: progress(f"[{name}] {message}")) if progress else None)
        grouped = result["observed_scores"].groupby(CELL_KEY, sort=False)
        for metric, prefix in [("r2", "real"), ("mae", "real_mae")]:
            result["summary"][f"{prefix}_low"] = grouped[metric].quantile(.16)
            result["summary"][f"{prefix}_high"] = grouped[metric].quantile(.84)
        results[name] = result
    settings = {**result["settings"], "n_neurons": len(columns), "neuron_seed": int(neuron_seed),
        "session_ranges_1based": {"Naive": [1, 6], "Experienced": [7, 12]},
        "sampling": "one_fixed_naive_subsample_without_replacement_all_experienced_neurons",
        "correction": ("maximum_R2_within_each_experience_across_conditions_modes_bins"
                       if n_permutations is not None else None),
        "points_per_group": {name: len(value["summary"]) for name, value in results.items()},
        "real_band": "16th-84th percentiles across train/test splits with fixed neurons"}
    return dict(
        summary=pd.concat({name: value["summary"] for name, value in results.items()}, names=["experience"]),
        observed_scores=pd.concat([value["observed_scores"].assign(experience=name)
                                   for name, value in results.items()], ignore_index=True),
        null_curves=pd.concat({name: value["null_curves"] for name, value in results.items()},
                              axis=1, names=["experience"]),
        null_mae_curves=pd.concat({name: value["null_mae_curves"] for name, value in results.items()},
                                  axis=1, names=["experience"]),
        neuron_inventory=inventory, neuron_selections=selections, settings=settings,
        preparation_settings=result["preparation_settings"])


def plot_experience_ridge_statistics(result, *, metric="r2"):
    """Only naive/experienced curves; R2 significance or descriptive MAE."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if metric not in ("r2", "mae"):
        raise ValueError("metric must be r2 or mae.")
    rows = result["summary"].reset_index()
    conditions = list(rows.condition.unique())
    modes = list(rows["mode"].unique())
    groups = list(rows.experience.unique())
    has_null = result["settings"]["n_permutations"] > 0
    stride = 2 if metric == "r2" and has_null else 1
    layout = {"height_ratios": [5, 1.2]*len(modes)} if stride == 2 else {}
    fig, axes = plt.subplots(stride*len(modes), len(conditions), squeeze=False,
        figsize=(7*len(conditions), (5 if stride == 2 else 4)*len(modes)), sharex="col",
        layout="constrained", gridspec_kw=layout)
    mean_column, null_column, band = (("observed_r2", "null_mean", "real") if metric == "r2"
                                     else ("observed_mae", "null_mae_mean", "real_mae"))
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax = axes[stride*row, col]
            for lane, name in enumerate(groups):
                curve = rows.loc[rows.condition.eq(condition) & rows["mode"].eq(mode)
                                 & rows.experience.eq(name)].sort_values("bin_start_s")
                x = (curve.bin_start_s+curve.bin_end_s)/2
                color = EXPERIENCE_COLORS[name]
                ax.plot(x, curve[mean_column], color=color, lw=2, marker="o", ms=3)
                ax.fill_between(x, curve[f"{band}_low"], curve[f"{band}_high"], color=color, alpha=.12)
                if has_null:
                    ax.plot(x, curve[null_column], color=color, lw=1.5, ls=(0, (2, 2)), alpha=.8)
                if stride == 2:
                    significant = curve.significant.to_numpy()
                    axes[stride*row+1, col].scatter(x[significant], np.full(significant.sum(), lane), color=color, s=22)
            ax.set(title=f"{CONDITIONS[condition]} | {mode.replace('_', ' ')}",
                   ylabel="Mean held-out R-squared" if metric == "r2" else "Mean held-out MAE (position units/s)")
            ax.axvline(0, color=".5", lw=1)
            if metric == "r2":
                ax.axhline(0, color=".6", lw=1, ls=":")
            if stride == 2:
                lane_ax = axes[stride*row+1, col]
                lane_ax.set(yticks=range(len(groups)), yticklabels=groups, ylim=(-.6, len(groups)-.4),
                    xlabel="Time from movement onset (s)", title="Within-group max-corrected p <= 0.05")
                lane_ax.axvline(0, color=".5", lw=1)
                for tick, name in zip(lane_ax.get_yticklabels(), groups):
                    tick.set_color(EXPERIENCE_COLORS[name])
            else:
                ax.set_xlabel("Time from movement onset (s)")
    handles = [Line2D([], [], color=EXPERIENCE_COLORS[name], lw=2, label=name) for name in groups]
    if has_null:
        handles += [Line2D([], [], color=".3", lw=2, label="Real"),
                    Line2D([], [], color=".3", lw=2, ls=(0, (2, 2)), label="Null")]
    axes[0, 0].legend(handles=handles, ncol=2, handlelength=4.5, fontsize=9)
    speed_filter = result["settings"].get("speed_filter", {})
    sample = " | Speed filter applied" if speed_filter.get("enabled") else ""
    fig.suptitle(f"{result['settings']['n_neurons']} fixed neurons/group | "
        f"{result['settings']['n_splits']} splits | {result['settings']['n_permutations']} permutations{sample}\n"
        "Shading: 16-84% across train/test splits; not a confidence interval")
    return fig, axes
