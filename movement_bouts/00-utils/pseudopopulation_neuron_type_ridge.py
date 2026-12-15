"""Equal-size neuron-type ridge decoding on an existing pseudopopulation."""

import numpy as np
import pandas as pd

from evaluation import NEURON_TYPE_COLORS
from pseudopopulation_matching import CONDITIONS
from pseudopopulation_ridge_statistics import CELL_KEY, compute_ridge_statistics

TYPE_CODES = {"Motor": 0, "Sensory": 1, "Sensorimotor": 2, "None": 3}


def sample_neuron_types(neuron_axis, classifications, *, n_neurons=50, n_splits=50,
                        neuron_seed=42, neuron_types=tuple(TYPE_CODES)):
    """Map exact IDs and draw one uniform, unreplaced population per type/repeat.

    Membership is fixed independently of activity/speed; preserve the saved
    neuron order inside each draw. Missing labels remain Unclassified.
    """
    for name, value, minimum in [("n_neurons", n_neurons, 1), ("n_splits", n_splits, 1),
                                  ("neuron_seed", neuron_seed, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if (neuron_axis.empty or not neuron_axis.index.is_unique or neuron_axis.index.name != "neuron_column"
            or neuron_axis.neuron_id.isna().any() or not neuron_axis.neuron_id.is_unique):
        raise ValueError("Need a unique saved neuron_column axis and unique, nonmissing neuron IDs.")
    if classifications.neuron_idx.isna().any() or not classifications.neuron_idx.is_unique:
        raise ValueError("Classification neuron_idx values must be unique and nonmissing.")
    if not classifications.cluster_encoding.isin(TYPE_CODES.values()).all():
        raise ValueError("Unknown or missing cluster_encoding; inspect the classification table.")
    neuron_types = tuple(neuron_types)
    if not neuron_types or len(set(neuron_types)) != len(neuron_types) or any(name not in TYPE_CODES for name in neuron_types):
        raise ValueError(f"Select one or more distinct neuron types from {tuple(TYPE_CODES)}.")
    inventory = neuron_axis.copy()
    codes = inventory.neuron_id.map(classifications.set_index("neuron_idx").cluster_encoding)
    inventory["neuron_type"] = codes.map({code: name for name, code in TYPE_CODES.items()}).fillna("Unclassified")
    pools = {name: np.flatnonzero(codes.eq(TYPE_CODES[name]).to_numpy()) for name in neuron_types}
    insufficient = {name: len(pool) for name, pool in pools.items() if len(pool) < n_neurons}
    if insufficient:
        raise ValueError(f"Need {n_neurons} neurons in every type; insufficient counts: {insufficient}.")
    rows = []
    for name, pool in pools.items():
        for repeat in range(n_splits):
            rng = np.random.default_rng(np.random.SeedSequence([int(neuron_seed), TYPE_CODES[name], repeat]))
            positions = np.sort(rng.choice(pool, size=n_neurons, replace=False))
            selected = inventory.iloc[positions].reset_index()
            selected.insert(0, "repeat", repeat)
            rows.append(selected)
    return inventory, pd.concat(rows, ignore_index=True)


def compute_neuron_type_ridge_statistics(prepared, classifications, *, n_neurons=50,
                                        n_splits=50, n_permutations=200, neuron_seed=42,
                                        analysis_window_s=(-1., 1.), target_column="early_speed_median",
                                        test_size=.2, inner_folds=5,
                                        alphas=(.001, .01, .1, 1., 10., 100., 1000., 10000., 100000.),
                                        random_state=42, permutation_seed=2026,
                                        neuron_types=tuple(TYPE_CODES), record_mae=False, progress=print):
    """Average joint neuron-subset/bout-split repetitions; correct WITHIN each type.

    Existing seeds share all target permutations and outer/inner splitting rules
    across types. Every permutation reuses exactly the observed neuron selections.
    No neuron-type contrasts, bout rematching, file I/O or resumable state.
    """
    inventory, selections = sample_neuron_types(prepared["neuron_axis"], classifications,
        n_neurons=n_neurons, n_splits=n_splits, neuron_seed=neuron_seed, neuron_types=neuron_types)
    results = {}
    for name in selections.neuron_type.unique():
        selected = selections.loc[selections.neuron_type.eq(name)]
        columns = selected.neuron_column.to_numpy().reshape(n_splits, n_neurons)
        if progress:
            progress(f"{name}: {n_neurons} neurons per repetition; {n_splits} repetitions")
        result = compute_ridge_statistics(prepared,
            analysis_window_s=analysis_window_s, target_column=target_column,
            n_splits=n_splits, n_permutations=n_permutations,
            test_size=test_size, inner_folds=inner_folds, alphas=alphas,
            random_state=random_state, permutation_seed=permutation_seed,
            neuron_columns_by_repeat=columns, record_mae=record_mae,
            progress=(lambda message, name=name: progress(f"[{name}] {message}")) if progress else None)
        grouped = result["observed_scores"].groupby(CELL_KEY, sort=False)
        bands = [("r2", "real")] + ([("mae", "real_mae")] if record_mae else [])
        for metric, prefix in bands:
            result["summary"][f"{prefix}_low"] = grouped[metric].quantile(.16)
            result["summary"][f"{prefix}_high"] = grouped[metric].quantile(.84)
        results[name] = result
    settings = {**result["settings"], "n_neurons": int(n_neurons), "neuron_seed": int(neuron_seed),
        "type_codes": {name: TYPE_CODES[name] for name in results},
        "sampling": "uniform_without_replacement_per_type_and_repeat",
        "correction": "maximum_R2_within_each_neuron_type_across_conditions_modes_bins",
        "points_per_type": {name: len(value["summary"]) for name, value in results.items()},
        "real_band": "16th-84th percentiles across joint neuron-subset/bout-split repetitions"}
    bundle = dict(
        summary=pd.concat({name: value["summary"] for name, value in results.items()}, names=["neuron_type"]),
        observed_scores=pd.concat([value["observed_scores"].assign(neuron_type=name)
                                   for name, value in results.items()], ignore_index=True),
        null_curves=pd.concat({name: value["null_curves"] for name, value in results.items()},
                              axis=1, names=["neuron_type"]),
        neuron_selections=selections, neuron_inventory=inventory, settings=settings,
        preparation_settings=result["preparation_settings"])
    if record_mae:
        bundle["null_mae_curves"] = pd.concat({name: value["null_mae_curves"] for name, value in results.items()},
                                              axis=1, names=["neuron_type"])
    return bundle


def plot_neuron_type_ridge_statistics(result, *, metric="r2"):
    """Compare types in four panels, with within-type significance lanes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if metric not in ("r2", "mae"):
        raise ValueError("metric must be r2 or mae.")
    rows = result["summary"].reset_index()
    if metric == "mae" and "observed_mae" not in rows:
        raise ValueError("This run did not record MAE.")
    conditions = list(rows.condition.unique())
    modes = list(rows["mode"].unique())
    types = list(rows.neuron_type.unique())
    significance_lanes = metric == "r2" and result["settings"]["n_permutations"] > 0
    stride = 2 if significance_lanes else 1
    grid = {"height_ratios": [5, 1.5]*len(modes)} if significance_lanes else {}
    fig, axes = plt.subplots(stride*len(modes), len(conditions), squeeze=False,
        figsize=(7*len(conditions), (5.5 if significance_lanes else 4)*len(modes)), sharex="col", layout="constrained",
        gridspec_kw=grid)
    mean, null, band, ylabel = (("observed_r2", "null_mean", "real", "Mean held-out R-squared")
        if metric == "r2" else ("observed_mae", "null_mae_mean", "real_mae", "Mean held-out MAE (position units/s)"))
    has_null = null in rows
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax = axes[stride*row, col]
            for lane, name in enumerate(types):
                curve = rows.loc[rows.condition.eq(condition) & rows["mode"].eq(mode)
                                 & rows.neuron_type.eq(name)].sort_values("bin_start_s")
                x = (curve.bin_start_s+curve.bin_end_s)/2
                color = NEURON_TYPE_COLORS[name]
                ax.plot(x, curve[mean], color=color, lw=2, marker="o", ms=3)
                ax.fill_between(x, curve[f"{band}_low"], curve[f"{band}_high"], color=color, alpha=.12)
                if has_null:
                    ax.plot(x, curve[null], color=color, lw=1.5, ls=(0, (2, 2)), alpha=.8)
                if significance_lanes:
                    significant = curve.significant.to_numpy()
                    axes[stride*row+1, col].scatter(x[significant], np.full(significant.sum(), lane), color=color, s=22)
            ax.set(title=f"{CONDITIONS[condition]} | {mode.replace('_', ' ')}", ylabel=ylabel)
            ax.axvline(0, color=".5", lw=1)
            if metric == "r2":
                ax.axhline(0, color=".6", lw=1, ls=":")
            if significance_lanes:
                lane_ax = axes[stride*row+1, col]
                lane_ax.set(yticks=range(len(types)), yticklabels=types, ylim=(-.6, len(types)-.4),
                    xlabel="Time from movement onset (s)", title="Within-type max-corrected p <= 0.05")
                for name, tick in zip(types, lane_ax.get_yticklabels()):
                    tick.set_color(NEURON_TYPE_COLORS[name])
                lane_ax.axvline(0, color=".5", lw=1)
            else:
                ax.set_xlabel("Time from movement onset (s)")
    handles = [Line2D([], [], color=NEURON_TYPE_COLORS[name], lw=2, label=name) for name in types]
    if has_null:
        handles += [Line2D([], [], color=".3", lw=2, label="Real"),
                    Line2D([], [], color=".3", lw=2, ls=(0, (2, 2)), label="Null")]
    axes[0, 0].legend(handles=handles, ncol=2, handlelength=4.5, fontsize=9)
    fig.suptitle(f"{result['settings']['n_neurons']} neurons/type | "
        f"{result['settings']['n_splits']} repetitions | {result['settings']['n_permutations']} permutations\n"
        "Shading: 16-84% across neuron-subset/bout-split repetitions; not a confidence interval")
    return fig, axes
