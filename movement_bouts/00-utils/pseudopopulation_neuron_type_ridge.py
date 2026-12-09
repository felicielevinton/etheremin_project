"""Equal-size neuron-type ridge decoding on an existing pseudopopulation."""

import numpy as np
import pandas as pd

from evaluation import NEURON_TYPE_COLORS
from pseudopopulation_matching import CONDITIONS
from pseudopopulation_ridge_statistics import CELL_KEY, compute_ridge_statistics

TYPE_CODES = {"Motor": 0, "Sensory": 1, "Sensorimotor": 2, "None": 3}


def sample_neuron_types(neuron_axis, classifications, *, n_neurons=50, n_splits=50,
                        neuron_seed=42):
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
    inventory = neuron_axis.copy()
    codes = inventory.neuron_id.map(classifications.set_index("neuron_idx").cluster_encoding)
    inventory["neuron_type"] = codes.map({code: name for name, code in TYPE_CODES.items()}).fillna("Unclassified")
    pools = {name: np.flatnonzero(codes.eq(code).to_numpy()) for name, code in TYPE_CODES.items()}
    insufficient = {name: len(pool) for name, pool in pools.items() if len(pool) < n_neurons}
    if insufficient:
        raise ValueError(f"Need {n_neurons} neurons in every type; insufficient counts: {insufficient}.")
    rows = []
    for name, code in TYPE_CODES.items():
        for repeat in range(n_splits):
            rng = np.random.default_rng(np.random.SeedSequence([int(neuron_seed), code, repeat]))
            positions = np.sort(rng.choice(pools[name], size=n_neurons, replace=False))
            selected = inventory.iloc[positions].reset_index()
            selected.insert(0, "repeat", repeat)
            rows.append(selected)
    return inventory, pd.concat(rows, ignore_index=True)


def compute_neuron_type_ridge_statistics(prepared, classifications, *, n_neurons=50,
                                        n_splits=50, n_permutations=200, neuron_seed=42,
                                        analysis_window_s=(-1., 1.), target_column="early_speed_median",
                                        test_size=.2, inner_folds=5,
                                        alphas=(.001, .01, .1, 1., 10., 100., 1000., 10000., 100000.),
                                        random_state=42, permutation_seed=2026, progress=print):
    """Average joint neuron-subset/bout-split repetitions; correct WITHIN each type.

    Existing seeds share all target permutations and outer/inner splitting rules
    across types. Every permutation reuses exactly the observed neuron selections.
    No neuron-type contrasts, bout rematching, file I/O or resumable state.
    """
    inventory, selections = sample_neuron_types(prepared["neuron_axis"], classifications,
        n_neurons=n_neurons, n_splits=n_splits, neuron_seed=neuron_seed)
    results = {}
    for name in TYPE_CODES:
        selected = selections.loc[selections.neuron_type.eq(name)]
        columns = selected.neuron_column.to_numpy().reshape(n_splits, n_neurons)
        if progress:
            progress(f"{name}: {n_neurons} neurons per repetition; {n_splits} repetitions")
        result = compute_ridge_statistics(prepared,
            analysis_window_s=analysis_window_s, target_column=target_column,
            n_splits=n_splits, n_permutations=n_permutations,
            test_size=test_size, inner_folds=inner_folds, alphas=alphas,
            random_state=random_state, permutation_seed=permutation_seed,
            neuron_columns_by_repeat=columns,
            progress=(lambda message, name=name: progress(f"[{name}] {message}")) if progress else None)
        grouped = result["observed_scores"].groupby(CELL_KEY, sort=False).r2
        result["summary"]["real_low"] = grouped.quantile(.16)
        result["summary"]["real_high"] = grouped.quantile(.84)
        results[name] = result
    settings = {**result["settings"], "n_neurons": int(n_neurons), "neuron_seed": int(neuron_seed),
        "type_codes": TYPE_CODES.copy(), "sampling": "uniform_without_replacement_per_type_and_repeat",
        "correction": "maximum_R2_within_each_neuron_type_across_conditions_modes_bins",
        "points_per_type": {name: len(value["summary"]) for name, value in results.items()},
        "real_band": "16th-84th percentiles across joint neuron-subset/bout-split repetitions"}
    return dict(
        summary=pd.concat({name: value["summary"] for name, value in results.items()}, names=["neuron_type"]),
        observed_scores=pd.concat([value["observed_scores"].assign(neuron_type=name)
                                   for name, value in results.items()], ignore_index=True),
        null_curves=pd.concat({name: value["null_curves"] for name, value in results.items()},
                              axis=1, names=["neuron_type"]),
        neuron_selections=selections, neuron_inventory=inventory, settings=settings,
        preparation_settings=result["preparation_settings"])


def plot_neuron_type_ridge_statistics(result):
    """Compare types in four panels, with within-type significance lanes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = result["summary"].reset_index()
    conditions = list(rows.condition.unique())
    modes = list(rows["mode"].unique())
    types = list(rows.neuron_type.unique())
    fig, axes = plt.subplots(2*len(modes), len(conditions), squeeze=False,
        figsize=(7*len(conditions), 5.5*len(modes)), sharex="col", layout="constrained",
        gridspec_kw={"height_ratios": [5, 1.5]*len(modes)})
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax, lane_ax = axes[2*row, col], axes[2*row+1, col]
            for lane, name in enumerate(types):
                curve = rows.loc[rows.condition.eq(condition) & rows["mode"].eq(mode)
                                 & rows.neuron_type.eq(name)].sort_values("bin_start_s")
                x = (curve.bin_start_s+curve.bin_end_s)/2
                color = NEURON_TYPE_COLORS[name]
                ax.plot(x, curve.observed_r2, color=color, lw=2, marker="o", ms=3)
                ax.fill_between(x, curve.real_low, curve.real_high, color=color, alpha=.12)
                ax.plot(x, curve.null_mean, color=color, lw=1.5, ls=(0, (2, 2)), alpha=.8)
                significant = curve.significant.to_numpy()
                lane_ax.scatter(x[significant], np.full(significant.sum(), lane), color=color, s=22)
            ax.set(title=f"{CONDITIONS[condition]} | {mode.replace('_', ' ')}", ylabel="Mean held-out R-squared")
            ax.axhline(0, color=".6", lw=1, ls=":")
            lane_ax.set(yticks=range(len(types)), yticklabels=types, ylim=(-.6, len(types)-.4),
                xlabel="Time from movement onset (s)", title="Within-type max-corrected p <= 0.05")
            for lane, tick in enumerate(lane_ax.get_yticklabels()):
                tick.set_color(NEURON_TYPE_COLORS[types[lane]])
            for panel in (ax, lane_ax):
                panel.axvline(0, color=".5", lw=1)
    handles = [Line2D([], [], color=NEURON_TYPE_COLORS[name], lw=2, label=name) for name in types]
    handles += [Line2D([], [], color=".3", lw=2, label="Real"),
                Line2D([], [], color=".3", lw=2, ls=(0, (2, 2)), label="Null")]
    axes[0, 0].legend(handles=handles, ncol=2, handlelength=4.5, fontsize=9)
    fig.suptitle(f"{result['settings']['n_neurons']} neurons/type | "
        f"{result['settings']['n_splits']} repetitions | {result['settings']['n_permutations']} permutations\n"
        "Shading: 16-84% across neuron-subset/bout-split repetitions; not a confidence interval")
    return fig, axes
